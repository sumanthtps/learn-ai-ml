@AGENTS.md

## Claude Code notes

- The rulebook above is the same file Codex reads (`AGENTS.md` links to `.codex/AGENTS.md`). The guide for each job is listed in `.codex/guides/README.md`; read the one for your job before starting.
- Skills for chapter work are in `.claude/skills/` (`youtube-chapter`, `web-chapter`, `review-chapter`, `topic-projects`). `.agents/skills/` links to them so Codex finds the same ones.
- Do not commit or push unless the owner asks. The working tree often holds uncommitted work from other sessions: never revert, reformat or stage files you were not asked to change.
- Dev server: the `docs-dev` entry in `.claude/launch.json` (port 3000). Ask AI bridge tests: `npm run test:ask-ai`.
