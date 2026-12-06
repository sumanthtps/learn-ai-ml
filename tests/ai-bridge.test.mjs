import {test} from 'node:test';
import assert from 'node:assert/strict';
import {mkdtemp, writeFile, rm, readdir} from 'node:fs/promises';
import {tmpdir} from 'node:os';
import {join} from 'node:path';
import {createBridge, cliInvocation, runCLI} from '../scripts/ai-bridge.mjs';

const token = 'test-bridge-token';
const options = {systemInstruction: 'Page context', messages: [{role: 'user', parts: [{text: 'Question'}]}]};

async function bridge(t, run) {
  const server = createBridge({token, run});
  await new Promise(resolve => server.listen(0, '127.0.0.1', resolve));
  t.after(() => new Promise(resolve => { server.close(resolve); server.closeAllConnections(); }));
  const url = `http://127.0.0.1:${server.address().port}/ask`;
  return (body = {provider: 'codex-cli', options}, headers = {}, signal, method = 'POST') => fetch(url, {
    method, signal,
    headers: {Origin: 'http://localhost:3000', 'Content-Type': 'application/json', 'X-AI-Bridge-Token': token, ...headers},
    ...(method === 'POST' ? {body: typeof body === 'string' ? body : JSON.stringify(body)} : {}),
  });
}

test('bridge forwards each provider and full context', async t => {
  const calls = [];
  const request = await bridge(t, async (...args) => { calls.push(args); return 'Answer'; });
  for (const provider of ['codex-cli', 'claude-cli']) {
    const result = await request({provider, options});
    assert.equal(result.status, 200);
    assert.deepEqual(await result.json(), {text: 'Answer'});
    assert.equal(calls.at(-1)[0], provider);
    assert.deepEqual(calls.at(-1)[1], options);
  }
});

test('preflight supports the deployed site and local network requests', async t => {
  const request = await bridge(t, () => assert.fail('must not run a CLI'));
  const result = await request(undefined, {Origin: 'https://learn-ai-ml.site'}, undefined, 'OPTIONS');
  assert.equal(result.status, 204);
  assert.equal(result.headers.get('Access-Control-Allow-Origin'), 'https://learn-ai-ml.site');
  assert.equal(result.headers.get('Access-Control-Allow-Private-Network'), 'true');
  assert.match(result.headers.get('Access-Control-Allow-Headers'), /X-AI-Bridge-Token/);
});

test('bridge rejects untrusted origins, wrong tokens and unsupported input before spawning', async t => {
  const request = await bridge(t, () => assert.fail('must not run a CLI'));
  assert.equal((await request(undefined, {Origin: 'https://untrusted.test'})).status, 403);
  assert.equal((await request(undefined, {Origin: ''})).status, 403);
  assert.equal((await request(undefined, {'X-AI-Bridge-Token': 'wrong'})).status, 401);
  assert.equal((await request(undefined, {'Content-Type': 'text/plain'})).status, 415);
  assert.equal((await request('{')).status, 400);
  assert.equal((await request(null)).status, 400);
  assert.equal((await request({provider: 'sh', options})).status, 400);
  assert.equal((await request({provider: 'codex-cli', options: {messages: []}})).status, 400);
  assert.equal((await request('x'.repeat(256_001))).status, 413);
});

test('CLI errors and empty responses reach the chat', async t => {
  let fail = true;
  const request = await bridge(t, async () => {
    if (fail) throw new Error('codex is not installed');
    return '';
  });
  const failed = await request();
  assert.equal(failed.status, 502);
  assert.match((await failed.json()).error, /not installed/);
  fail = false;
  assert.match((await (await request()).json()).error, /empty answer/);
});

test('disconnect aborts generation and releases the single active request', async t => {
  let started;
  const ready = new Promise(resolve => { started = resolve; });
  let stopped;
  const aborted = new Promise(resolve => { stopped = resolve; });
  const request = await bridge(t, async (_provider, _options, signal) => {
    if (signal.aborted) throw signal.reason;
    if (!started) return 'Next answer';
    started();
    started = null;
    return new Promise((resolve, reject) => signal.addEventListener('abort', () => {
      stopped();
      reject(signal.reason);
    }, {once: true}));
  });
  const controller = new AbortController();
  const pending = request(undefined, {}, controller.signal);
  await ready;
  assert.equal((await request()).status, 429);
  controller.abort();
  await assert.rejects(pending, {name: 'AbortError'});
  await aborted;
  assert.equal((await request()).status, 200);
});

test('CLI invocations use fixed commands and restricted execution settings', () => {
  const codex = cliInvocation('codex-cli', '/tmp/answer.txt');
  assert.equal(codex.command, 'codex');
  assert(codex.args.includes('read-only'));
  assert(codex.args.includes('features.shell_tool=false'));
  assert(codex.args.includes('--ignore-user-config'));
  assert(codex.args.includes('--ephemeral'));
  const claude = cliInvocation('claude-cli', 'unused');
  assert.equal(claude.command, 'claude');
  assert.equal(claude.args[claude.args.indexOf('--tools') + 1], '');
  assert(claude.args.includes('--strict-mcp-config'));
  assert(claude.args.includes('--no-session-persistence'));
  assert.throws(() => cliInvocation('arbitrary-command', 'unused'));
});

test('real child processes receive stdin, return clean answers and remove temporary files', async t => {
  const directory = await mkdtemp(join(tmpdir(), 'ai-cli-stubs-'));
  const previousPath = process.env.PATH;
  t.after(async () => {
    process.env.PATH = previousPath;
    await rm(directory, {recursive: true, force: true});
  });
  const script = `#!${process.execPath}
const fs = require('node:fs');
const args = process.argv.slice(2);
let input = '';
process.stdin.on('data', chunk => input += chunk);
process.stdin.on('end', () => {
  const payload = JSON.parse(input.split('CONVERSATION (JSON data; model means a previous assistant answer):\\n\\n')[1].split('\\n\\nWrite only')[0]);
  if (payload[0].parts[0].text !== 'Question') process.exit(2);
  fs.appendFileSync(${JSON.stringify(join(directory, 'working-dirs'))}, process.cwd() + '\\n');
  const outputIndex = args.indexOf('--output-last-message');
  if (outputIndex >= 0) fs.writeFileSync(args[outputIndex + 1], 'Codex answer');
  else console.log(JSON.stringify({is_error: false, result: 'Claude answer'}));
});
`;
  for (const command of ['codex', 'claude']) await writeFile(join(directory, command), script, {mode: 0o700});
  process.env.PATH = directory;
  const controller = new AbortController();
  assert.equal(await runCLI('codex-cli', options, controller.signal), 'Codex answer');
  assert.equal(await runCLI('claude-cli', options, controller.signal), 'Claude answer');
  const {readFile} = await import('node:fs/promises');
  const directories = (await readFile(join(directory, 'working-dirs'), 'utf8')).trim().split('\n');
  assert.equal(directories.length, 2);
  for (const cwd of directories) await assert.rejects(readdir(cwd), {code: 'ENOENT'});
});

test('missing CLI and cancelled subprocesses produce usable errors', async t => {
  const directory = await mkdtemp(join(tmpdir(), 'ai-cli-errors-'));
  const previousPath = process.env.PATH;
  t.after(async () => {
    process.env.PATH = previousPath;
    await rm(directory, {recursive: true, force: true});
  });
  process.env.PATH = directory;
  await assert.rejects(runCLI('codex-cli', options, new AbortController().signal), /not installed/);
  await writeFile(join(directory, 'claude'), `#!${process.execPath}\nsetTimeout(() => {}, 30_000);\n`, {mode: 0o700});
  const signal = AbortSignal.timeout(60);
  await assert.rejects(runCLI('claude-cli', options, signal), error => error === signal.reason);
});

test('pairing gives the token to trusted origins only and reports installed CLIs', async t => {
  const server = createBridge({
    token,
    run: () => assert.fail('must not run a CLI'),
    detect: async () => ({'codex-cli': true, 'claude-cli': false}),
  });
  await new Promise(resolve => server.listen(0, '127.0.0.1', resolve));
  t.after(() => new Promise(resolve => { server.close(resolve); server.closeAllConnections(); }));
  const base = `http://127.0.0.1:${server.address().port}`;
  const pair = (headers = {}, method = 'GET') => fetch(`${base}/pair`, {
    method,
    headers: {Origin: 'http://localhost:3000', 'X-AI-Bridge-Pair': '1', ...headers},
  });

  const paired = await pair();
  assert.equal(paired.status, 200);
  assert.equal(paired.headers.get('Access-Control-Allow-Origin'), 'http://localhost:3000');
  assert.equal(paired.headers.get('Cache-Control'), 'no-store');
  assert.deepEqual(await paired.json(), {token, providers: {'codex-cli': true, 'claude-cli': false}});

  const deployed = await pair({Origin: 'https://learn-ai-ml.site'});
  assert.equal(deployed.status, 200);

  for (const origin of ['https://untrusted.test', 'https://learn-ai-ml.site.evil.test', '']) {
    const refused = await pair({Origin: origin});
    assert.equal(refused.status, 403);
    assert(!(await refused.text()).includes(token));
  }
  assert.equal((await pair({'X-AI-Bridge-Pair': ''})).status, 400);
  assert.equal((await pair({}, 'POST')).status, 405);

  const preflight = await pair({'Access-Control-Request-Headers': 'x-ai-bridge-pair'}, 'OPTIONS');
  assert.equal(preflight.status, 204);
  assert.match(preflight.headers.get('Access-Control-Allow-Headers'), /X-AI-Bridge-Pair/);
  assert.match(preflight.headers.get('Access-Control-Allow-Methods'), /GET/);
});
