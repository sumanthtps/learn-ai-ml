These rule-specific Markdown files are useful for building the HackerRank-specific accessibility knowledge base inside the Claude plugin.

They provide actual implementation examples, successful fixes, failed approaches, HRDS component behavior and code-level investigation techniques.

I would organize this additional knowledge into the following categories:
Category	Rules covered
Semantic structure	heading-order, heading-level-order, semantic-heading, semantic-heading-misused, p-as-heading, structure-major-problems
ARIA and interactivity	aria-command-name, aria-required-attr, aria-role-invalid, nested-interactive
Accessible names	button-name, link-name, label, label-content-name-mismatch, speech-accessible-name-missing
Keyboard accessibility	scrollable-region-focusable
Visual accessibility	color-contrast, target-size
Responsive accessibility	resize-text-does-not-respond, content-horizontal-scroll, text-spacing-overlap
Images	alt-text-essential-image-text
Additional subagent: HackerRank accessibility knowledge specialist
This subagent should provide the auditing agents with:
- Previously successful fixes and unsuccessful approaches.
- HRDS component-specific accessibility patterns.
- Source-code locations and investigation techniques.
- Common React, TypeScript, SCSS and ARIA mistakes.
- Recommended remediation based on previously resolved issues.
- Regression scenarios to verify fixes.
Important auditing safeguards
The plugin should not blindly consider a previously successful fix proof of WCAG compliance.

For example, the target-size agent must consider WCAG 2.5.8 exceptions before reporting every control smaller than 24 × 24 CSS pixels. Similarly, the heading agent must distinguish structural accessibility failures from heading-related best practices. The historical fixes should serve as investigation references, not universal compliance rules.

The plugin's knowledge should therefore have three separate layers:
Layer 1 — Compliance standards
WCAG 2.1 AA, WCAG 2.2 AA, Section 508, EN 301 549
Layer 2 — Audit methodology
Deque checkpoints, applicability, testing procedures, exceptions and evidence requirements
Layer 3 — HackerRank engineering knowledge
Rule-specific Markdown files, HRDS patterns, successful fixes, failed attempts and regression checks
Specialized auditing subagents
Manual testing, manual review, keyboard, screen reader, visual accessibility, compliance validation and reporting
I would preserve the original Markdown files individually rather than merge them into a single large instruction file. This allows Claude to retrieve only the relevant rule knowledge during an audit, reducing context consumption.

Current status: These files establish 22 distinct rule-specific knowledge entries. The complete Excel checklist inventory still needs to be incorporated, and the final Claude plugin package has not yet been generated.

Most importance should be given to deque checklist
Understood. The Deque accessibility checklist will be the primary source of truth for the entire Claude plugin. Everything else will support the Deque audit methodology, not replace it.
Knowledge priority
Priority	Knowledge source	Purpose
P0 — Primary	Deque checklist and checkpoint guidelines	What to test, how to test, applicability, exceptions and pass/fail criteria
P1	WCAG 2.1 AA and 2.2 AA	Validate success criteria and compliance
P1	Section 508 and EN 301 549	Validate additional US and European requirements
P2	Accessibility Mastery Notion documentation	Supplement testing methodology and practical knowledge
P3	Existing accessibility reports	Identify checkpoints requiring manual testing and review
P4	Rule-specific Markdown files	Historical fixes, failed approaches and HackerRank-specific implementation knowledge
Deque-driven agent architecture
Accessibility Audit Orchestrator
Coordinates testing and validates coverage
Deque Checklist Knowledge Base
Primary audit authority
Checkpoint IDs · Test procedures · Applicability · Exceptions · Expected results
Manual To-Do Fetcher
Retrieval only
Manual Review Fetcher
Retrieval only
Keyboard Auditor
Screen Reader Auditor
Visual Accessibility Auditor
DOM & ARIA Auditor
Compliance Validator
WCAG · Section 508 · EN 301 549
Independent Audit Judge
Evidence validation · False positive elimination · Coverage verification
Final Accessibility Report
Mandatory instructions for every auditing agent
1. Retrieve the relevant Deque checkpoint before testing.
2. Understand the checkpoint's applicability and exceptions.
3. Follow the Deque testing procedure.
4. Inspect every applicable element and interactive state.
5. Collect actual evidence before determining the result.
6. Map the finding to the exact Deque checkpoint and applicable compliance standards.
7. Never mark a checkpoint as passed simply because axe-core reports no violations.
8. Never assume an untested checkpoint is not applicable.
9. Never fabricate screen reader announcements or manual testing results.
10. Use historical HackerRank fixes only after establishing the actual accessibility issue.
Plugin design principle
The plugin should be checkpoint-driven, not violation-driven.

Instead of simply scanning a webpage and reporting whatever issues it finds, the agent must systematically go through the Deque checklist, determine what applies, execute the prescribed testing procedure and account for every checkpoint.

This ensures coverage even when automated tools fail to detect an accessibility issue. Where Deque guidance is ambiguous or conflicts with a normative standard, the agent must consult the applicable standard and document the discrepancy.

I'll treat this priority as a core architectural requirement for the plugin. The plugin package itself has not yet been generated.

In notion, in mastery sheet is there get the data from there also on how to test
Worked for 42s
I’ll check the Accessibility Mastery pages in Notion for practical testing procedures and map them to the Deque-driven audit workflow.
Fetched Notion testing pages and extracted data, checklists, and guidance
Yes. I accessed your Accessibility Mastery Notion page. It contains 13 accessibility training sessions, three KT sessions, tool usage guides, cheat sheets, hands-on exercises and a complete audit workflow.

This should be a core testing knowledge base within the Claude plugin, alongside the Deque checklist.

The distinction is important:
- Deque checklist: What to test, applicability, exceptions and pass/fail criteria.
- Accessibility Mastery: How to perform the tests, which tools to use, how to identify issues and collect evidence.
- Historical Markdown files: How similar issues were previously resolved in HackerRank.
Testing knowledge retrieved from Notion
Notion source	Knowledge to incorporate into the plugin
Session 01	Image classification, alternative text, captions, audio descriptions and four axe scanning flows
Session 02	Contrast, resize, reflow, text spacing, hover and focus content
Session 03	Keyboard navigation, focus management, keyboard traps and shortcuts
Session 04	Time limits, flashing content, skip navigation, page titles and link purpose
Session 05	Screen reader testing, read mode, focus mode and announcements
Session 06	Form validation, error messages, predictable behavior and status announcements
Session 07	Pointer gestures, semantic HTML, tables, headings and lists
Session 08	Full-page and partial-page scans, coverage tracking
Session 09	Six additional WCAG 2.2 A/AA criteria
Session 10	Section 508 and EN 301 549 testing
Session 11	Scope decisions and iframe testing
Session 12	Hidden dropdowns and emulating focused pages
Session 13	LNRSVD methodology and additional manual checkpoints
KT 1	Complete manual audit methodology
KT 3	Interviews V2 audit workflow and reporting
Cheat Sheets	WCAG testing matrix, screen reader commands and expected widget behavior
How the agent should use this knowledge
For example, the agent should not receive an instruction as generic as "Check keyboard accessibility." It needs executable testing instructions derived from the training material.
Example: Deque 2.4.3 — Focus Order
Testing methodology: Session 03 and KT 3What to test

Whether keyboard focus follows a meaningful and logical sequence.

How to test
1. Identify all interactive components.
2. Navigate using Tab from the beginning of the page.
3. Record the focused element after every keypress.
4. Open dropdowns, dialogs and other interactive components.
5. Verify initial focus, navigation within the component and focus restoration.
6. Repeat using Shift+Tab.
7. Compare the observed sequence against the expected meaningful order.
Issues to detect
- Focus lost after an interaction.
- Focus moving behind a modal.
- Illogical focus jumps.
- Incorrect focus restoration.
- Focus moving to hidden elements.
Evidence required

Element selector, actual focus sequence, expected sequence, reproduction steps and applicable checkpoint.
LNRSVD testing methodology
This is particularly important for the screen reader subagent, as explained in Sessions 05 and 13.
Check	Agent responsibility
L — Label	Verify visible labels and their associations
N — Name	Inspect the computed accessible name
R — Role	Verify the correct semantic role
S — State	Verify expanded, collapsed, checked, selected and other applicable states
V — Value	Verify current values and value changes
D — Descriptive	Determine whether the information is meaningful in context
The agent must predict the expected announcement before testing, compare it with actual screen reader output and map discrepancies to the relevant Deque checkpoints. Announcement order differences alone should not be treated as failures.
Knowledge base structure
I propose keeping the testing material separate from the agent instructions so Claude can retrieve relevant knowledge without loading everything into its context.
 knowledge/
deque-checkpoints/
Primary checklist, methodology and exceptions
testing-methodology/
Notion training sessions and practical testing procedures
compliance-standards/
WCAG, Section 508 and EN 301 549
component-testing/
Expected keyboard and screen reader behavior by widget
tool-guides/
axe, DevTools, NVDA, VoiceOver, ANDI and CCA
historical-fixes/
All supplied rule-specific Markdown files
audit-examples/
Existing reports and verified issue examples
Mandatory audit workflow
Based on the Notion KT documentation:
1. Identify pages, components and interactive states.
2. Fetch applicable Deque checkpoints.
3. Retrieve Manual Test – To do checkpoints.
4. Retrieve Need manual review checkpoints separately.
5. Review existing automated scan results.
6. Perform combined keyboard and screen reader testing.
7. Perform reverse keyboard navigation.
8. Perform visual, resize, reflow and text spacing tests.
9. Test remaining Deque checkpoints.
10. Validate Section 508 and EN 301 549 requirements.
11. Independently validate findings and eliminate false positives.
12. Generate the final accessibility report.
The key requirement is that every agent retrieves both the Deque checkpoint and its corresponding practical testing methodology before executing a test.

I have now retrieved the relevant training content from all 13 sessions, KT 1, KT 3 and the cheat sheets. KT 2, the complete tool guides, embedded screenshots and the original Excel inventory still need full extraction. The plugin package has not yet been generated.

It should provide rule wise resolution on what, how the test is done
Exactly. The plugin should contain a rule-wise accessibility testing playbook, not just a collection of guidelines or generic agent instructions.

Every Deque checkpoint should have its own detailed knowledge file explaining what to test, how to test, how to identify violations, when to report them and how to resolve them.
1. Rule-wise knowledge structure
Every rule should follow a standardized format.
Section	Information
Checkpoint ID	Exact Deque checkpoint ID
Rule description	What the rule means
Compliance mapping	WCAG version, success criterion, level, Section 508 and EN 301 549 where applicable
Applicability	Which elements and scenarios must be tested
What to test	Specific accessibility requirements
How to test	Step-by-step execution from Deque and Accessibility Mastery
Tools	Browser automation, DOM inspection, screen reader, CCA, etc.
Issue detection	How the agent identifies a genuine violation
Pass criteria	Expected compliant behavior
Fail criteria	Conditions that establish a violation
Exceptions	Valid exceptions and false-positive scenarios
Resolution	Recommended code-level fixes
Historical knowledge	Successful and unsuccessful HackerRank fixes
Regression testing	How to verify the resolution
Evidence	Required screenshots, selectors, measurements and observations
References	Original Deque and Notion sources
2. Example rule-wise knowledge files
Rule: 1.4.12.a — Text Spacing
WCAG 1.4.12 · Level AA · Notion Session 02What to test

Ensure content remains readable and functional when users customize text spacing.

How to test

Apply the following CSS properties to the rendered text:
line-height: 1.5 !important;
letter-spacing: 0.12em !important;
word-spacing: 0.16em !important;
Apply paragraph spacing of at least 2em after paragraphs.

How to find issues

Inspect text overlap, clipped content, disappearing labels, inaccessible buttons, fixed-height containers and long unbroken text.

Resolution
- Remove restrictive fixed widths and heights.
- Allow text and flex containers to wrap.
- Use flexible container sizing.
- Apply overflow-wrap: anywhere where appropriate.
HackerRank historical resolution

The Interview V2 login page required flexible content widths and wrapping of short URLs. text-spacing-overlap.md


Testing reference: Accessibility Mastery — Session 02
Rule: 2.5.8 — Target Size (Minimum)
WCAG 2.2 · Level AA · Notion Session 09What to test

Whether pointer targets meet minimum size or an applicable exception.

How to test

Identify the actual clickable element, not just its visible icon. Measure its rendered dimensions using browser DevTools or getBoundingClientRect().

How to find issues

Inspect icon buttons, close buttons, checkboxes, input action icons, menu triggers and compact controls.

Exceptions

Evaluate spacing, equivalent controls, inline targets, user-agent-controlled targets and essential presentation before reporting a failure.

Resolution
.interactive-control {
  min-width: 24px;
  min-height: 24px;
}
HackerRank historical resolution

Apply sizing to the actual HRDS button rather than its outer wrapper. Verify the selector matches the rendered DOM. target-size.md


Testing reference: Accessibility Mastery — Session 09
3. Rule categories the plugin should cover
Rule category	Testing methodology
Text alternatives	Image classification, decorative vs informative images, accessible names
Multimedia	Captions, transcripts, audio descriptions, player controls
Semantic structure	Headings, landmarks, tables, lists, grouping, reading order
Visual accessibility	Contrast, color, text spacing, zoom, reflow
Keyboard accessibility	Focus order, traps, shortcuts, keyboard operability
Screen reader	LNRSVD, announcements, navigation modes, live regions
Pointer accessibility	Gestures, cancellation, dragging, target size
Forms	Labels, instructions, required fields, errors, authentication
Predictability	Context changes, consistent navigation and identification
Section 508	Applicable additional US requirements
EN 301 549	Applicable additional European requirements
4. How the agents should retrieve and execute rules
Accessibility HTML report
Existing checkpoint statuses
Manual To-Do Fetcher
Fetch checkpoint IDs only, with associated page and status
Manual Review Fetcher
Fetch checkpoints and existing review evidence
Rule Knowledge Retriever
Deque checkpoint + Notion methodology + historical resolutions
Specialized Testing Agent
Execute rule-specific test procedures and collect evidence
Audit Judge
Validate applicability, exceptions, evidence and compliance mapping
Rule-wise Findings & Resolutions
Actual behavior · Expected behavior · Root cause · Recommended fix · Retest procedure
5. Core architectural requirements
- Deque first: Preserve the original checklist and testing methodology as the primary audit reference.
- Rule-wise coverage: Include all 79 original Deque checkpoints, the six additional WCAG 2.2 criteria and applicable Section 508 and EN requirements from the supplied checklist.
- Notion integration: Extract practical testing steps and map them to individual checkpoints instead of simply storing entire training sessions.
- Independent retrieval agents: Manual To-Do and Manual Review fetchers must not perform audits or change results.
- Evidence-based findings: Never fabricate manual testing or screen reader observations. Mark unavailable tests as pending or blocked.
- Resolution knowledge: Include successful fixes, failed attempts, code examples and regression tests from your uploaded Markdown files.
- Audit-only by default: Recommend resolutions without modifying application source code unless explicitly requested.
The intended outcome is a Claude plugin that behaves like a trained accessibility auditor with detailed, checkpoint-specific testing and resolution knowledge.

The examples above establish the proposed format. The complete rule-wise knowledge base and installable plugin package have not yet been generated.

It should have the capability to connect to the notion to fetch and write the results and suggestions on what needs to be fixed
Yes. Notion integration should be a built-in capability of the Claude accessibility plugin, with both read and write access through the Notion MCP (Model Context Protocol).

The plugin should use Notion as a live knowledge source and an accessibility audit management system, while keeping the Deque checklist as the primary authority for testing.
1. Notion integration capabilities
Capability	Agent responsibility
Fetch knowledge	Retrieve Accessibility Mastery sessions, testing methodology and cheat sheets
Fetch audit scope	Retrieve URLs, features, components and previous audit results
Fetch manual checkpoints	Retrieve checkpoints requiring manual testing or review from connected sources
Write audit findings	Create structured, rule-wise accessibility findings
Suggest resolutions	Provide recommended fixes, code examples and applicable historical solutions
Update results	Record verified Pass, Fail, Not Applicable or Blocked statuses
Track regressions	Record retest results without deleting previous findings
Sync knowledge	Retrieve updated testing guidelines when needed
2. MCP connection
Claude Code supports bundling MCP servers directly inside plugins. The official Notion MCP supports reading and updating workspace content after OAuth authentication. Notion Docs+1


The plugin's .mcp.json configuration would contain:
{
  "mcpServers": {
    "notion": {
      "type": "http",
      "url": "https://mcp.notion.com/mcp"
    }
  }
}
Authentication would happen through Claude Code's /mcp command. No hardcoded Notion credentials would be included.
3. Additional Notion subagents
Subagent	Responsibility	Access
notion-knowledge-fetcher	Retrieve testing procedures and training material	Read
notion-scope-fetcher	Retrieve pages, features and audit scope	Read
notion-history-fetcher	Retrieve previous violations and resolutions	Read
notion-results-writer	Publish independently validated findings	Read + Write
notion-regression-updater	Update findings after retesting	Read + Write
Only the designated publishing and regression agents should have write access.
4. Proposed Notion audit workspace
Accessibility Audit Hub
Accessibility Mastery
Existing training knowledge — read-only
Deque Checklist
Primary checkpoint knowledge base
Audit Scope
Pages, features, components and states
Manual Testing Results
Checkpoint-wise testing outcomes
Accessibility Violations
Confirmed findings and supporting evidence
Resolution Knowledge Base
Recommended fixes and historical solutions
Regression Tracking
Fix verification and retest history
Compliance Dashboard
WCAG, Section 508 and EN 301 549 coverage
5. Example finding written to Notion
This is an illustrative result, not a newly discovered HackerRank issue.
A11Y-001 — Missing accessible name for close button
Fail
Severity: Serious (illustrative)
Feature	Interview V2
Component	Permission dialog
WCAG	4.1.2 — Name, Role, Value
Rule	button-name
Testing method	Screen reader + DOM inspection
Dev status	Open
What was tested

Whether the icon-only close button exposes a meaningful accessible name.

How to reproduce

Open the permission dialog, navigate to the close button using Tab and inspect its computed accessible name and screen reader announcement.

Example actual behavior

The screen reader announces "button" without its purpose.

Expected behavior

The screen reader communicates the button's purpose, such as "Close permission dialog, button."

Suggested resolution

Before:
<HRIconButton onClick={onClose}>
  <HRCrossIcon />
</HRIconButton>
After:
<HRIconButton
  onClick={onClose}
  aria-label={t('close_permission_dialog')}
>
  <HRCrossIcon aria-hidden="true" />
</HRIconButton>
Regression testing

Verify accessible name, keyboard activation, dialog dismissal, focus restoration and actual screen reader announcements.

References

Accessibility Mastery — Session 13 and supplied historical button-name.md.
6. Proposed plugin commands
Command	Purpose
/a11y:setup-notion	Configure the audit workspace
/a11y:sync-knowledge	Fetch updated Notion testing knowledge
/a11y:audit	Perform a Deque-driven accessibility audit
/a11y:manual-todo	Retrieve pending manual checkpoints
/a11y:manual-review	Retrieve checkpoints requiring manual review
/a11y:rule	Explain what to test, how to test and how to resolve a specific rule
/a11y:publish	Write validated results and suggested fixes to Notion
/a11y:retest	Verify fixes and update Notion results
/a11y:coverage	Generate checkpoint-wise compliance coverage
7. End-to-end workflow
Deque checklist
What to test
Notion Mastery
How to test
Accessibility Audit Agents
Rule-wise execution and evidence collection
Independent Audit Judge
Validate findings and exceptions
Resolution Specialist
Root cause, recommended fix and regression steps
Notion Results Writer
Publish findings, suggestions and coverage
Developer remediation and QA retesting
Update existing findings without creating duplicates
The plugin should maintain a closed-loop accessibility workflow: Learn → Test → Identify → Validate → Suggest Fix → Publish → Retest.

By default, I would keep your existing Accessibility Mastery pages read-only and publish audit results to a separate, configurable Notion destination. Writes should require an authorized connection and preserve existing developer and QA comments.

This integration is technically supported, but the plugin package and its live Notion write integration have not yet been implemented or tested. No Notion pages have been modified.

for screen reader activity get some idea. but it should be able to update the results by asking where to update if it excel, it should go on and update
Understood. The plugin should be destination-independent and capable of updating actual audit results wherever you maintain them, rather than restricting reporting to Notion.
1. Screen reader testing strategy
The screen reader agent should use the LNRSVD methodology from Accessibility Mastery — Session 13, combined with Deque checkpoint guidelines.
Testing technique	Agent capability
Accessibility tree	Inspect accessible names, roles, states and values
DOM inspection	Validate ARIA attributes and semantic relationships
Keyboard automation	Execute Tab, Shift+Tab, Enter, Space, Escape and arrow navigation
Dynamic state testing	Validate expanded, collapsed, selected and checked states
Focus tracking	Track focus order, focus loss and restoration
Screen reader integration	Capture actual NVDA or VoiceOver announcements when supported by the environment
Assisted manual testing	Ask the tester to perform specific actions and provide actual announcements when direct screen reader access is unavailable
The agent must distinguish between programmatically verified accessibility properties and actual screen reader behavior. An accessibility tree alone cannot establish that a screen reader announces everything correctly.
2. Dynamic result destination
At the beginning of an audit, or before publishing results, the plugin should ask:
Where should the accessibility results be updated?
Illustrative plugin interaction Excel workbook
 Google Sheets
 Notion page or database
 HTML report
 CSV, JSON or Markdown file
Once you provide the destination, the agent should inspect its existing structure and update it directly using the appropriate connector or file-handling tool.
3. Excel and Google Sheets integration
For your existing accessibility checklist workbooks, the agent should:
- Identify the correct workbook and worksheet.
- Understand existing columns, checkpoint IDs and status values.
- Match audit findings with their corresponding Deque checklist rows.
- Update verified testing results.
- Add actual behavior, expected behavior, evidence and recommended fixes in appropriate columns.
- Populate the issues report worksheet.
- Update testing and retesting dates.
- Preserve formatting, formulas, unrelated rows and existing developer comments.
- Read back the updated rows to verify that the changes succeeded.
Example updated checklist
Deque checkpoint	Result	QA comments
1.4.12.a — Text Spacing	Pass	No clipping after applying required spacing
2.1.1.a — Keyboard	Fail	Close button cannot be activated using keyboard
2.4.3.a — Focus Order	Fail	Focus moves behind open dialog
2.5.8 — Target Size	Pass	Measured target meets minimum dimensions
4.1.2 — Name, Role, Value	Manual review	Actual NVDA announcement pending
These are illustrative results. The agent must populate actual results only after testing.
4. Revised subagent architecture
Accessibility Audit Orchestrator
Deque Rule Knowledge Base
What to test · How to test · Exceptions · Resolutions
Manual To-Do Fetcher
Manual Review Fetcher
Keyboard Auditor
Screen Reader Auditor
Visual Auditor
DOM & ARIA Auditor
Compliance Validator
Resolution Specialist
Independent Audit Judge
Evidence and false-positive validation
Result Destination Manager
Ask the user where to update results
Excel Writer
Google Sheets Writer
Notion Writer
Report Writer
Write Verification Agent
Verify updates, preserve data and prevent duplicates
5. Required integrations
Integration	Purpose
Playwright	Browser interaction and keyboard testing
Chrome DevTools	DOM, accessibility tree and computed styles
axe-core	Automated accessibility violations
Notion MCP	Fetch knowledge and update audit results
Google Sheets API / MCP	Read and update online checklists
Excel file handling	Direct .xlsx workbook updates
Microsoft Graph / compatible connector	Update authorized cloud-hosted Excel workbooks
Screen reader adapter	Actual assistive technology testing where available
6. Plugin operating modes
Mode	Behavior
Learn	Explain a Deque rule, testing methodology and resolution
Audit	Perform checkpoint-wise accessibility testing
Manual To-Do	Fetch and test pending manual checkpoints
Manual Review	Investigate existing findings requiring human judgment
Suggest Fix	Provide code-level remediation recommendations
Publish	Update the selected Excel, Google Sheets, Notion or report destination
Retest	Verify fixed issues and update existing results
Full Audit	Execute the complete audit and publishing workflow
The ultimate objective is an end-to-end accessibility auditing agent, not just an accessibility knowledge assistant. It should test, identify, validate, recommend fixes and update your existing audit documents directly.

Live screen reader access and write permissions will depend on the available runtime and authenticated connectors. These are architectural requirements at this stage; the plugin itself has not yet been built or tested.

every update should be recorded in deque chrome extension, add agent for that also
Yes. Deque axe DevTools Chrome Extension should be the primary audit recording system. Excel, Google Sheets and Notion should receive synchronized results after they have been recorded in Deque wherever supported.

I'll add a dedicated subagent named deque-extension-recorder.
1. Deque Extension Recorder Agent
Responsibility	Agent behavior
Extension detection	Verify axe DevTools is installed and authenticated
Test configuration	Select WCAG 2.2 AA and configure audit settings
Saved tests	Create or locate the appropriate saved test
Full-page scan	Record automated accessibility violations
Partial-page scan	Test individual components
User Flow scan	Capture dynamic states, dropdowns, dialogs and drawers
Manual issue logging	Record independently validated manual violations
Manual review	Confirm or dismiss existing potential violations
Guided testing	Complete Intelligent Guided Tests using verified observations
Evidence	Capture screenshots, selectors and source code
Export	Export recorded findings in supported formats
Verification	Confirm that findings have actually been saved
Deque officially supports manual issue creation, saved tests, guided testing, review and export through its Pro extension. Deque Docs+1

2. How the agent should record manual issues
Deque — Add Manual Issue workflow
1. Open the page and reproduce the accessibility issue.
2. Open Chrome DevTools → axe DevTools.
3. Open the appropriate saved test.
4. Select Add Manual Issue.
5. Search for the relevant Deque checkpoint or issue description.
6. Select the exact affected element.
7. Select related elements, if applicable.
8. Save the issue.
9. Verify the issue appears in the saved test.
10. Export and synchronize the result to the requested destination.
Deque automatically associates manual issues with evidence such as selectors, source code, screenshots, rule help and remediation guidance. Deque Docs

3. Result handling
Audit result	Deque recording action
Automated violation	Retain existing violation; avoid duplication
Manual failure	Add Manual Issue
Manual review — confirmed	Mark as an issue
Manual review — false positive	Mark as not an issue
Pass	Record using supported guided-test or checklist functionality
Not applicable	Record wherever the extension supports it; otherwise preserve in the external checklist
Blocked	Preserve pending status and explain the blocker
Fixed	Retest and record the verified outcome while preserving audit history
Not every external checklist status necessarily has an equivalent writable field in axe DevTools. The agent must not create artificial violations just to record passed or not-applicable checkpoints.
4. Updated complete agent architecture
Accessibility Audit Orchestrator
Deque Checklist Knowledge Base
Primary authority — what to test, how to test and exceptions
Manual To-Do Fetcher
Manual Review Fetcher
Notion Knowledge Fetcher
Historical Fix Retriever
Keyboard Auditor
Screen Reader Auditor
Visual Accessibility Auditor
DOM & ARIA Auditor
Pointer Accessibility Auditor
508 & EN Compliance Auditor
Independent Audit Judge
Validate evidence, applicability and false positives
Resolution Specialist
Rule-wise fixes and regression steps
Deque Extension Recorder
Mandatory recording stage
Save issues · Review results · Capture evidence · Export
Result Destination Manager
Ask the user where to synchronize results
Excel
Google Sheets
Notion
HTML / CSV / JSON
Synchronization & Verification Agent
Verify consistency between Deque and the selected destination
5. Additional plugin commands
Command	Purpose
/a11y:deque-setup	Verify extension availability and settings
/a11y:deque-scan	Run and save accessibility scans
/a11y:deque-record	Record validated manual issues
/a11y:deque-review	Resolve potential violations
/a11y:deque-export	Export recorded results
/a11y:deque-sync	Synchronize Deque results with external documents
/a11y:deque-retest	Retest previously reported violations
6. Mandatory safeguards
- Never mark an issue as recorded until it is verified in Deque.
- Never duplicate an existing violation.
- Never select an incorrect checkpoint just to save an issue.
- Never fabricate screen reader results.
- Preserve page URLs, component states and audit history.
- Track pending synchronization if any write fails.
- Do not modify internal extension storage or use undocumented private APIs.
7. Technical implementation
The plugin should use a combination of Playwright or Chrome DevTools MCP for webpage testing and a desktop computer-use adapter for interacting with the actual axe DevTools panel.

Important limitation: Running axe-core through Playwright does not automatically create a saved issue in the Deque Chrome extension. Direct interaction with the extension requires a compatible browser or desktop automation environment. I have verified Deque's supported recording workflow, but the automation adapter still needs implementation and live testing.

The final architectural principle is:

Deque checklist → Test → Validate → Suggest resolution → Record in Deque → Synchronize to Excel, Notion or another selected destination → Verify.

This recording stage is mandatory, not optional.

if any doubts it should ask
Absolutely. Ask rather than assume should be a mandatory instruction across every subagent in the plugin.
Human clarification protocol
The agent must ask you whenever uncertainty could affect the accuracy of the audit.
Situation	What the agent should ask
Unclear scope	Is this component or feature included in the audit?
Ambiguous Deque checkpoint	Does this requirement apply to the current component?
Unclear expected behavior	What is the intended functionality of this component?
Screen reader limitations	Can you perform these steps using NVDA and provide the actual announcement?
Third-party components	Should this component be audited and reported separately?
Authentication	Can you log in to the required test environment?
Deque extension access	Which saved test should I record this issue under?
Result destination	Where should I update the results — Excel, Google Sheets or Notion?
Ambiguous spreadsheet rows	Which worksheet and checkpoint row should be updated?
Uncertain resolution	Is modifying the shared HRDS component permitted?
Conflicting guidelines	Present the discrepancy and request clarification where necessary.
Existing violations	Should this finding update an existing issue or be recorded separately?
Dedicated clarification coordinator
Add a subagent called human-clarification-coordinator.

Its responsibilities:
- Collect unresolved questions from all subagents.
- Eliminate duplicate questions.
- Explain why clarification is required.
- Provide relevant evidence and possible options.
- Record your answers for reuse throughout the audit.
- Continue testing independent checkpoints while affected checkpoints remain pending.
- Revalidate pending checkpoints after clarification.
Mandatory instructions for all agents
# Human Clarification Policy

1. Never assume missing facts or expected functionality.
2. Consult the Deque checklist first.
3. Consult Accessibility Mastery and supporting knowledge.
4. If uncertainty remains, ask the user a specific question.
5. Explain the uncertainty and its impact on the audit.
6. Do not fabricate evidence or screen reader announcements.
7. Do not assign Pass, Fail or Not Applicable without
   sufficient supporting evidence.
8. Mark unresolved checkpoints as Pending Clarification.
9. Preserve the user's clarification in the audit history.
10. Never ask the same resolved question again unless
    the context has materially changed.
11. Continue independent testing wherever possible.
12. Verify all updates made to Deque and external reports.
The agent should be autonomous where it has sufficient evidence and interactive where human judgment or assistance is required.

It should never compromise audit accuracy just to complete the checklist.

This is now an additional requirement for the plugin design, not yet an implemented feature.

It should use any inbuilt or browsers in system
Yes. The plugin should be browser-independent and environment-aware, using available browser capabilities rather than requiring a specific automation framework.
Browser and tool selection
The agent should automatically detect available tools and select the most appropriate one.
Browser / Tool	Purpose
Built-in Claude browser	Navigate, inspect and interact with pages when available
Google Chrome	Primary browser for Deque axe DevTools recording
Microsoft Edge	Chromium-based accessibility testing
Safari	Native macOS VoiceOver testing
Firefox	Cross-browser accessibility verification
Playwright	Browser automation and keyboard interaction
Chrome DevTools MCP	DOM inspection, accessibility tree and computed styles
Computer Use	Interact with browser extensions and native applications
LambdaTest	Remote browser and Windows NVDA testing, if connected
Dedicated subagent: environment-manager
This agent should automatically discover and manage:
- Installed browsers and available browser automation tools.
- Existing authenticated browser sessions.
- Deque axe DevTools extension availability.
- Operating system and installed screen readers.
- Available MCP integrations.
- Browser permissions and accessibility testing capabilities.
- Alternative testing methods when the preferred tool is unavailable.
Tool selection workflow
Environment Manager
Discover available capabilities
Built-in browser
Installed browsers
Browser MCP tools
Computer Use
Native screen readers
Remote browsers
Select the best available tool for each checkpoint
Execute and validate accessibility tests
Record verified findings in Deque
Update the requested result destination
Mandatory environment policies
- Prefer existing tools over installing unnecessary dependencies.
- Reuse authenticated browser sessions when authorized.
- Do not require Playwright if an existing browser tool can perform the test reliably.
- Use actual screen readers whenever available.
- Use Chrome with axe DevTools for mandatory Deque recording.
- Never silently skip a checkpoint because a tool is unavailable.
- Ask the user when additional permissions, authentication or manual assistance are required.
- Record which browser, OS, tool and version were used for each test.
The plugin should adapt to the user's environment, rather than forcing the user to adapt to the plugin.

These capabilities will depend on the permissions and tools exposed to Claude at runtime. Browser discovery and fallback adapters remain to be implemented in the plugin.

store all the rules and how to test inside the extension only
Understood. All accessibility rules, testing procedures and resolution knowledge must be bundled inside the Claude plugin itself. It should not depend on Notion or external websites to retrieve its core testing knowledge during an audit.
1. Self-contained plugin structure
 accessibility-auditor/
.claude-plugin/Plugin configuration
agents/Specialized accessibility auditing subagents
commands/Audit, test, review, record and publish commands
knowledge/Complete bundled accessibility knowledge
deque-checklist/79 original Deque checkpoints — highest priority
wcag-2.2/Six additional A/AA criteria
section-508/Applicable US accessibility requirements
en-301-549/Applicable European accessibility requirements
testing-methodology/Testing procedures extracted from Accessibility Mastery
screen-reader/LNRSVD, NVDA, VoiceOver and widget behavior
historical-resolutions/All uploaded rule-specific fixes and failed attempts
tool-guides/Deque extension, browser and accessibility testing instructions
exceptions/Applicability conditions and false-positive prevention
rule-index.jsonSearchable mapping of checkpoint IDs, rules and testing procedures
integrations/Deque, Notion, Excel, Google Sheets and browser adapters
schemas/Audit evidence and result formats
scripts/Rule retrieval, result processing and verification
 .mcp.json
 README.md
2. Everything stored rule-wise
Each individual checkpoint file must contain:
- Original Deque checkpoint ID and description.
- What to test and why.
- Detailed step-by-step testing methodology from Deque and Accessibility Mastery.
- Browser automation and manual testing procedures.
- Screen reader expectations.
- Applicability, exceptions and edge cases.
- Pass, fail and not-applicable criteria.
- Common violations and false positives.
- Recommended resolutions with code examples.
- Historical successful and unsuccessful fixes.
- Regression testing procedures.
- Evidence collection requirements.
- Compliance mappings and source references.
3. External connections are for execution and updates
Capability	External dependency
Rule knowledge	None — bundled locally
Testing methodology	None — bundled locally
Resolution knowledge	None — bundled locally
Compliance mappings	None — bundled locally
Website testing	Available browser
Screen reader testing	Available assistive technology
Recording violations	Deque Chrome extension
Updating results	Excel, Google Sheets or Notion
Refreshing knowledge	Optional Notion synchronization
Notion should remain available for fetching updated knowledge and publishing results, but it must not be a mandatory dependency for understanding or executing a rule.
4. Mandatory agent behavior
Every auditing agent must first retrieve the relevant rule from the plugin's local knowledge base. It should load only the relevant checkpoints into context, execute their testing procedures and collect evidence.

If the bundled information is insufficient or ambiguous, the agent should ask you rather than invent a testing procedure.

The plugin should be a portable, self-contained accessibility auditing toolkit with built-in Deque knowledge, not a wrapper around external documentation.

I'm treating "extension" here as the Claude plugin, not modifying Deque's proprietary Chrome extension itself. The package and complete embedded rule inventory still need to be built.

It should be compatible with both claude and codex, if can't create separate extension
Yes. The accessibility auditing toolkit should support both Claude Code and OpenAI Codex.

The preferred architecture is a shared accessibility knowledge base with platform-specific integrations. If their plugin formats are incompatible, the deliverables should be two separately installable packages, containing identical accessibility rules and testing procedures.
Cross-platform architecture
Accessibility Auditor — Shared Core
One consistent source of accessibility knowledgeDeque checklist · Notion testing methodology

WCAG · Section 508 · EN 301 549

Rule-wise resolutions · Historical fixes

Audit policies · Evidence validation
Claude Code
- Claude-native subagents
- Skills and commands
- MCP integrations
- Available browser tools
Codex
- Codex-native workflows
- Agent skills
- MCP integrations
- Available browser tools
I verified that OpenAI supports portable plugin manifests, reusable SKILL.md files and MCP configurations. Its documentation also provides a migration path for Claude Code plugins. Claude-specific agents and commands may require adaptation into Codex-compatible skills. OpenAI Developers+1

Feature compatibility requirements
Capability	Claude	Codex
Embedded Deque checklist	Required	Required
Rule-wise testing methodology	Required	Required
Rule-wise resolutions	Required	Required
Separate manual To-Do fetcher	Required	Required
Separate manual review fetcher	Required	Required
Specialized auditing agents	Required	Required
Browser auto-discovery	Runtime dependent	Runtime dependent
Screen reader testing	Runtime dependent	Runtime dependent
Deque Chrome extension recording	Runtime dependent	Runtime dependent
Excel updates	Required adapter	Required adapter
Google Sheets updates	Required adapter	Required adapter
Notion read and write	Required adapter	Required adapter
Human clarification	Required	Required
False-positive validation	Required	Required
Regression testing	Required	Required
Proposed deliverables
a11y-auditor-claude.zip
Claude Code compatible plugin
a11y-auditor-codex.zip
OpenAI Codex compatible plugin
a11y-auditor-source.zip
Shared source code, knowledge base, adapters and build scripts
Both installable packages should contain the complete knowledge base independently. Neither should require the other package or a live Notion connection to understand accessibility rules.

There should be no difference in auditing methodology or compliance judgment between Claude and Codex. Only the platform-specific execution mechanisms should differ.

These are the proposed deliverables, not existing downloadable files. The packages still need to be generated, and live browser, screen reader, Deque extension and external document integrations must be tested on both platforms before claiming full compatibility.

first priority is claude now, I need everything in one
start building
Worked for 16m 3s
Listed files and read skills
Used skill-creator skill
Extracted accessibility PDF guidelines
Searched the web
Inspected PDF structure and extracted 99 accessibility results
Built the deliverables
Searched the web
Rendered accessibility PDFs and analyzed images for structured audit sources
I’ve extracted all 79 original Deque checkpoint IDs and their source methodology. The supplied report also contains six WCAG 2.2 additions and fourteen Section 508/EN checklist entries, giving the plugin 99 checklist entries to account for. I’m keeping the older Deque wording intact and separating standards corrections from it.
Structured the toolkit
Verified source data, workbook links, reports, and course resources
Finalized standards, audit package, and workflow design
Searched the web
Built an accessibility rules workbook
Built an accessibility testing mastery package and onboarding resources
Implemented the package
Built supplement rows and analyzed image sources
The rule-by-rule playbooks are drafted for all 99 entries. I also found a few differences between the historical checklist and formal standards, including the Focus Not Obscured criterion number and several regulatory clause labels. I’ll preserve the original checklist identifiers for reporting and flag the corrected mappings separately.
Assembled the toolkit
Built the accessibility auditing CLI plugin
The offline queue parser is working against your supplied accessibility report: it found 132 “Manual Test – To do” rows and 74 “Need manual review” rows, with all 206 mapped to bundled checkpoint IDs. I’m now connecting that to the audit agents and adding guarded result writers so an unverified test cannot be published as a pass.
int-accessibility-2026-filtered-interviews-v2-2026-12-16.jsonCode
These are the kind of violations we need to find. No hallucinations
We need to check from both interviewer and candidate sied
Worked for 5m 29s
I’ll make role coverage mandatory: candidate and interviewer will be audited separately, even when they share the same URL or component. A finding will require observed evidence from the affected role and state; historical violations will be examples, not presumed defects.
Inspected data files and accessibility auditor project files
The package now has the full 99-entry rule index and 22 historical fix references. I’m adding a role-specific coverage ledger, so the candidate side cannot inherit a pass from the interviewer side, and vice versa.
Inspected accessibility audit files and implemented role coverage checks
Searched the web
Inspected accessibility auditor rules and reports
Searched the web for Claude Code plugins reference agents skills CLAUDE_PLUGIN_ROOT plugin directory local plugin-dir
Built accessibility audit policy, agents, tests, and inspected normalizer bug
The Claude agents and commands are now assembled. I’m running the final checks against the original report and a synthetic Excel workbook, including rejection of missing evidence, wrong-role evidence and unverified Deque records.
Strengthened evidence gates, verified tests, and packaged accessibility audit artifacts
Claude Accessibility Auditor — V1
I've built the first version as a single, self-contained Claude Code plugin, including separate interviewer and candidate auditing workflows.
A11y Auditor — Claude
Version 0.1.0 · 762 KB · 176 files10 offline validation tests passed
Download complete plugin
Download a11y-auditor-claude.zip⁠
What's included
Rule-wise playbooks99
Specialized subagents18
Claude commands10
Historical resolution files22
Knowledge source	Included
Original Deque checkpoints	79
Additional WCAG 2.2 criteria	6
Section 508 checklist entries	7
EN 301 549 checklist entries	7
Accessibility Mastery	Testing methodology derived from all 13 sessions and three KT sessions
Historical fixes	Successful and unsuccessful approaches
Screen reader methodology	LNRSVD, NVDA and VoiceOver
Original Deque guidelines	Bundled PDF and rule-wise extracted guidance
All core testing knowledge is stored inside the plugin.
Interviewer and candidate coverage
Both sides must be tested independently.
Interviewer side
- Lobby and permissions
- Interview controls
- Question library
- Editor and question panels
- Notes, chat and settings
- Dialogs and state changes
Candidate side
- Login and guidelines
- Device permissions
- Question instructions
- Editor and workspace
- Chat and settings
- Waiting and error states
These are discovery areas, not assumed product features. The agent verifies which components actually exist.

A passed checkpoint on the interviewer side cannot automatically become a pass on the candidate side.
Anti-hallucination safeguards
The plugin includes mandatory evidence requirements before publishing results.
Situation	Required behavior
Historical violation found in knowledge base	Reproduce before reporting
axe-core reports a potential issue	Validate manually
Screen reader unavailable	Ask for assistance
Selector cannot be verified	Do not invent one
Applicability uncertain	Ask for clarification
Candidate side not accessible	Mark coverage as blocked
Deque recording not verified	Block external publication of failures
No observed evidence	Reject the finding
Excel row mapping uncertain	Ask before updating
The independent audit judge is responsible for reviewing actual evidence and rejecting unsupported findings. There is no minimum violation count or issue-finding quota.
Installation
Extract the ZIP, open Terminal and run Claude Code with the plugin directory:
claude --plugin-dir /path/to/a11y-auditor
Then start with:
/a11y:doctor
This checks the available local tools, browsers and dependencies.
Available commands
Command	Purpose
/a11y:audit	Complete accessibility audit
/a11y:rule	Rule-wise testing and resolution guidance
/a11y:manual-todo	Retrieve manual testing checkpoints
/a11y:manual-review	Retrieve manual review checkpoints
/a11y:deque-record	Record verified findings in Deque
/a11y:publish	Update Excel, Sheets or Notion
/a11y:retest	Verify accessibility fixes
/a11y:coverage	Review checkpoint and role coverage
/a11y:doctor	Discover available tools
/a11y:sync-knowledge	Retrieve updated Notion knowledge
Validation completed
I tested the queue extraction against your supplied accessibility HTML report.
Historical report extraction
Manual Test – To do
132
Need manual review
74
Successfully mapped to bundled checkpoint IDs206 / 206
The Excel writer was also tested using a synthetic workbook, including preservation of formulas, formatting, comments and unrelated rows.
Current limitations
- Live Claude Code, browser, screen reader and Deque extension integration still require testing on your system.
- Notion and cloud spreadsheet writes require authenticated connections.
- The original Excel workbook was not available; its supplied PDF export was incorporated instead.
- Notion testing procedures are bundled as operational knowledge, but original training videos and GIFs are not included.
- Evidence safeguards reduce hallucination risk but cannot guarantee that every AI-generated observation is correct.
The ZIP includes the installation guide, source references, validation results, agent definitions, rule knowledge and integration instructions. Everything required for this Claude-first version is in one package.
