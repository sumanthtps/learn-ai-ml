# Website

This website is built using [Docusaurus](https://docusaurus.io/), a modern static website generator.

### Installation

```
$ npm ci
```

### Local Development

```
$ npm start
```

This command starts a local development server and opens up a browser window. Most changes are reflected live without having to restart the server.

### Ask AI with Codex CLI or Claude Code

Ask AI supports Gemini / Groq API keys, Codex CLI, and Claude Code. Choose the
provider in the chat composer or AI settings. Gemini / Groq remains the default;
the AI news editor continues to use those API keys.

To use an installed CLI and its existing sign-in:

1. Sign in from a terminal with `codex login` or `claude auth login`.
2. From this project, run `npm run ai:bridge` with Node.js 22 or newer.
3. Open Ask AI and pick **Codex** or **Claude** in the composer. The page finds
   the running bridge and fills in its token by itself; the composer shows
   **Connected** when it has. Allow local network access if your browser
   requests it.
4. Keep the bridge running while you chat. Each bridge restart creates a new
   token, and the page picks it up again without any pasting. The token is also
   printed in the terminal, and **AI settings → Address and token** holds it, in
   case you need to enter one by hand.

The bridge listens only on `127.0.0.1:4318`. Its `/pair` route hands the token
only to the local development origins and the trusted site origins, and only for
a request that carries the `X-AI-Bridge-Pair` header, which makes the browser run
a CORS check first; any other website is refused and cannot read the answer. It sends page context, the selected
passage and recent chat messages to your selected CLI through standard input.
Each answer starts a fresh CLI process in a temporary directory, with no saved
CLI conversation. Claude tools and external MCP servers are disabled. Codex
uses its read-only sandbox with its shell tool disabled and user config ignored.
Provider credentials stay in your CLI installation; no API key is required in
the browser for CLI mode. Provider usage limits and charges still apply.

The hosted site can use a bridge running on the reader's computer when the
browser permits localhost requests. The bridge must run on the same computer
as the browser. Connection errors appear in chat; CLI mode never silently
switches to an API provider.

Use `AI_BRIDGE_PORT` to change the port and update the local bridge address in
settings. The bridge accepts local development origins and
`https://learn-ai-ml.site` (including `www`). For another deployment, set
`AI_BRIDGE_ORIGINS` to a comma-separated list of exact trusted origins when
starting the bridge. Keep its token private.

Run `npm run test:ask-ai` to check provider routing and the bridge without
making paid model calls.

### Build

```
$ npm run build
```

This command generates static content into the `build` directory and can be served using any static contents hosting service.

### Deployment

#### Vercel

Vercel uses `npm ci` and `npm run build`, then serves `build/`, as configured in
`vercel.json`. Commit both `package.json` and `package-lock.json` when changing
dependencies. The project uses the public npm registry through `.npmrc`.

The production build uses Docusaurus Faster for bundling and minification and
shares compiled MDX between the client and server. `npm run build` sets a 4 GiB
Node heap and limits build concurrency to leave memory for rendering pages and
creating the search index. Vercel uses the same build command.

For an isolated build, set `DOCUSAURUS_GENERATED_FILES_DIR_NAME` and pass an
output directory, for example:

```bash
DOCUSAURUS_GENERATED_FILES_DIR_NAME=.docusaurus-verify npm run build -- --out-dir .lecture-import/build-verify
```

`vscode-languageserver-types` is an explicit runtime dependency because Mermaid's
Langium parser imports it directly without declaring it in its own dependencies.
Keep it installed even though this site does not use a VS Code language server.

To verify a deployment from a clean install, run `npm ci` followed by
`npm run build`. When retrying a previously failed Vercel deployment after this
dependency fix, redeploy with **Use existing Build Cache** unchecked.

#### GitHub Pages

In the repository’s **Settings → Pages → Build and deployment**, select
**GitHub Actions** as the publishing source. The **Deploy Docusaurus to GitHub
Pages** workflow runs `npm ci` and `npm run build` on pushes to `main` and
publishes `build/`. It uses the origin and base path reported by GitHub Pages.
To rebuild the current `main` without a new commit, use **Run workflow** on the
workflow’s Actions page.
# learn-ai-ml
