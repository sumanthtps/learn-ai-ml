const {test, after} = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const os = require('node:os');
const path = require('node:path');
const ts = require('typescript');

const temp = fs.mkdtempSync(path.join(os.tmpdir(), 'ask-ai-tests-'));
for (const name of ['aiSettings', 'askAI', 'gemini']) {
  const source = fs.readFileSync(path.join(__dirname, '../src/lib', `${name}.ts`), 'utf8');
  fs.writeFileSync(path.join(temp, `${name}.js`), ts.transpileModule(source, {
    compilerOptions: {module: ts.ModuleKind.CommonJS, target: ts.ScriptTarget.ES2022},
  }).outputText);
}
after(() => fs.rmSync(temp, {recursive: true, force: true}));
const {DEFAULT_AI_SETTINGS, loadAISettings, saveAISettings, clearAISettings} = require(path.join(temp, 'aiSettings.js'));
const {generateTutorAnswer, askAIConfigurationError} = require(path.join(temp, 'askAI.js'));
const options = {systemInstruction: 'PAGE CONTENT:\nExample page', messages: [{role: 'user', parts: [{text: 'Explain this selection'}]}]};
const json = (body, status = 200) => new Response(JSON.stringify(body), {status});

function mockFetch(t, handler) {
  const original = global.fetch;
  global.fetch = handler;
  t.after(() => { global.fetch = original; });
}

for (const [provider, label] of [['codex-cli', 'Codex CLI'], ['claude-cli', 'Claude Code']]) {
  test(`${label} routes context and history to the bridge without leaking API keys`, async t => {
    const controller = new AbortController();
    mockFetch(t, async (url, init) => {
      assert.equal(String(url), 'http://127.0.0.1:4318/ask');
      assert.equal(init.signal, controller.signal);
      assert.equal(init.headers['X-AI-Bridge-Token'], 'test-token');
      assert.deepEqual(JSON.parse(init.body), {provider, options});
      assert(!init.body.includes('secret-key'));
      return json({text: ' An answer '});
    });
    const result = await generateTutorAnswer({...DEFAULT_AI_SETTINGS, askAIProvider: provider, cliBridgeToken: 'test-token', geminiApiKey: 'secret-key'}, options, controller.signal);
    assert.deepEqual(result, {text: 'An answer', provider: label});
  });
}

test('API mode keeps Gemini and Groq fallback', async t => {
  const calls = [];
  mockFetch(t, async url => {
    calls.push(String(url));
    return calls.length === 1 ? json({error: {message: 'Offline'}}, 503)
      : json({choices: [{message: {content: 'Fallback answer'}}]});
  });
  const result = await generateTutorAnswer({...DEFAULT_AI_SETTINGS, geminiApiKey: 'gemini', groqApiKey: 'groq'}, options);
  assert.equal(result.provider, 'Groq');
  assert.equal(result.fallbackReason, 'Offline');
  assert.equal(calls.length, 2);
});

test('CLI failures are actionable and never fall back to a cloud API', async t => {
  let calls = 0;
  mockFetch(t, async () => { calls++; return json({error: 'Sign in first'}, 502); });
  await assert.rejects(generateTutorAnswer({...DEFAULT_AI_SETTINGS, askAIProvider: 'claude-cli', cliBridgeToken: 'token', geminiApiKey: 'key'}, options), /Sign in first/);
  assert.equal(calls, 1);
});

test('unreachable bridge, empty replies and cancellation have distinct outcomes', async t => {
  const settings = {...DEFAULT_AI_SETTINGS, askAIProvider: 'codex-cli', cliBridgeToken: 'token'};
  mockFetch(t, async () => { throw new TypeError('fetch failed'); });
  await assert.rejects(generateTutorAnswer(settings, options), /npm run ai:bridge/);
  global.fetch = async () => json({text: ' '});
  await assert.rejects(generateTutorAnswer(settings, options), /empty answer/);
  global.fetch = async () => { throw new DOMException('Stopped', 'AbortError'); };
  await assert.rejects(generateTutorAnswer(settings, options), {name: 'AbortError'});
});

test('configuration requires the selected provider credentials and a loopback URL', () => {
  assert.match(askAIConfigurationError(DEFAULT_AI_SETTINGS), /key/);
  const settings = {...DEFAULT_AI_SETTINGS, askAIProvider: 'codex-cli', cliBridgeToken: 'token'};
  assert.equal(askAIConfigurationError(settings), '');
  assert.match(askAIConfigurationError({...settings, cliBridgeToken: ''}), /token/);
  for (const cliBridgeUrl of ['https://example.com', 'http://127.0.0.1.evil.test:4318', 'http://user:password@localhost:4318', 'http://localhost:4318/path', 'invalid']) {
    assert.match(askAIConfigurationError({...settings, cliBridgeUrl}), /local bridge address/);
  }
});

test('old settings migrate and CLI preferences persist and reset', t => {
  const storage = () => {
    const data = new Map();
    return {getItem: key => data.get(key) ?? null, setItem: (key, value) => data.set(key, value), removeItem: key => data.delete(key)};
  };
  global.window = {sessionStorage: storage(), localStorage: storage(), dispatchEvent() {}};
  t.after(() => { delete global.window; });
  window.localStorage.setItem('learn-ai-ml:ai-settings:v1', JSON.stringify({geminiApiKey: 'old-key', geminiModel: 'gemini-2.5-flash'}));
  const loaded = loadAISettings();
  assert.equal(loaded.askAIProvider, 'auto');
  assert.equal(loaded.geminiApiKey, 'old-key');
  assert.equal(loaded.geminiModel, DEFAULT_AI_SETTINGS.geminiModel);
  saveAISettings({...loaded, askAIProvider: 'claude-cli', cliBridgeToken: 'token'});
  assert.equal(loadAISettings().askAIProvider, 'claude-cli');
  assert.equal(loadAISettings().cliBridgeToken, 'token');
  assert.equal(window.localStorage.getItem('learn-ai-ml:ai-settings:v1'), null);
  clearAISettings();
  assert.deepEqual(loadAISettings(), DEFAULT_AI_SETTINGS);
});
