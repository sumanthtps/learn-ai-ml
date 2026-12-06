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

const {pairBridge, ensureBridgeToken, askAIReadinessError} = require(path.join(temp, 'askAI.js'));
const codex = {...DEFAULT_AI_SETTINGS, askAIProvider: 'codex-cli'};
const pairing = {token: 'fresh-token', providers: {'codex-cli': true, 'claude-cli': false}};

test('a CLI provider without a token pairs with the bridge before asking', async t => {
  const calls = [];
  mockFetch(t, async (url, init) => {
    calls.push([new URL(String(url)).pathname, init.headers['X-AI-Bridge-Token']]);
    return String(url).endsWith('/pair') ? json(pairing) : json({text: 'Paired answer'});
  });
  const result = await generateTutorAnswer(codex, options);
  assert.deepEqual(result, {text: 'Paired answer', provider: 'Codex CLI'});
  assert.deepEqual(calls, [['/pair', undefined], ['/ask', 'fresh-token']]);
});

test('a token from a restarted bridge is replaced once and the question is retried', async t => {
  const calls = [];
  mockFetch(t, async (url, init) => {
    const route = new URL(String(url)).pathname;
    calls.push([route, init.headers['X-AI-Bridge-Token']]);
    if (route === '/pair') return json(pairing);
    return init.headers['X-AI-Bridge-Token'] === 'fresh-token' ? json({text: 'Retried answer'}) : json({error: 'Bridge token does not match.'}, 401);
  });
  const result = await generateTutorAnswer({...codex, cliBridgeToken: 'stale-token'}, options);
  assert.equal(result.text, 'Retried answer');
  assert.deepEqual(calls, [['/ask', 'stale-token'], ['/pair', undefined], ['/ask', 'fresh-token']]);
});

test('a second rejection is reported and never loops', async t => {
  let asks = 0;
  mockFetch(t, async url => {
    if (String(url).endsWith('/pair')) return json(pairing);
    asks++;
    return json({error: 'Bridge token does not match.'}, 401);
  });
  await assert.rejects(generateTutorAnswer({...codex, cliBridgeToken: 'stale-token'}, options), /does not match/);
  assert.equal(asks, 2);
});

test('pairing failures explain how to start the bridge and never reach the ask route', async t => {
  const paths = [];
  mockFetch(t, async url => { paths.push(new URL(String(url)).pathname); throw new TypeError('fetch failed'); });
  await assert.rejects(generateTutorAnswer(codex, options), /npm run ai:bridge/);
  assert.deepEqual(paths, ['/pair']);
});

test('pairBridge sends the pairing header, validates the address and reports old bridges', async t => {
  mockFetch(t, async (url, init) => {
    assert.equal(String(url), 'http://127.0.0.1:4318/pair');
    assert.equal(init.headers['X-AI-Bridge-Pair'], '1');
    return json({token: 'abc', providers: {'codex-cli': true}});
  });
  assert.deepEqual(await pairBridge('http://127.0.0.1:4318'), {token: 'abc', providers: {'codex-cli': true, 'claude-cli': false}});
  await assert.rejects(pairBridge('https://example.com'), /local bridge address/);
  global.fetch = async () => json({error: 'This site is not allowed to use the local AI bridge.'}, 403);
  await assert.rejects(pairBridge('http://127.0.0.1:4318'), /not allowed/);
  global.fetch = async () => json({});
  await assert.rejects(pairBridge('http://127.0.0.1:4318'), /too old/);
  global.fetch = async () => { throw new TypeError('fetch failed'); };
  await assert.rejects(pairBridge('http://127.0.0.1:4318'), /npm run ai:bridge/);
});

test('a caller abort stops pairing as an abort, not as an offline bridge', async t => {
  const controller = new AbortController();
  mockFetch(t, (_url, init) => new Promise((_resolve, reject) => init.signal.addEventListener('abort', () => reject(new Error('aborted')))));
  const pending = pairBridge('http://127.0.0.1:4318', controller.signal);
  controller.abort();
  await assert.rejects(pending, {name: 'AbortError'});
});

test('readiness ignores a missing CLI token but still checks the address and API keys', async t => {
  assert.equal(askAIReadinessError(codex), '');
  assert.match(askAIReadinessError({...codex, cliBridgeUrl: 'https://example.com'}), /local bridge address/);
  assert.match(askAIReadinessError(DEFAULT_AI_SETTINGS), /key/);
  mockFetch(t, async () => json(pairing));
  assert.equal((await ensureBridgeToken(codex)).cliBridgeToken, 'fresh-token');
  assert.equal((await ensureBridgeToken({...codex, cliBridgeToken: 'kept'})).cliBridgeToken, 'kept');
  assert.equal((await ensureBridgeToken(DEFAULT_AI_SETTINGS)).cliBridgeToken, '');
});
