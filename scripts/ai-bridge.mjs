import {spawn} from 'node:child_process';
import {randomBytes, timingSafeEqual} from 'node:crypto';
import {mkdtemp, readFile, rm} from 'node:fs/promises';
import {createServer} from 'node:http';
import {tmpdir} from 'node:os';
import {join} from 'node:path';
import {pathToFileURL} from 'node:url';

const MAX_BODY = 256_000;
const DEFAULT_ORIGINS = ['https://learn-ai-ml.site', 'https://www.learn-ai-ml.site'];

function localOrigin(origin) {
  try {
    const url = new URL(origin);
    return ['http:', 'https:'].includes(url.protocol)
      && ['localhost', '127.0.0.1', '[::1]'].includes(url.hostname) && url.origin === origin;
  } catch {
    return false;
  }
}

function validOptions(options) {
  return options && typeof options.systemInstruction === 'string' && options.systemInstruction.length <= 100_000
    && Array.isArray(options.messages) && options.messages.length > 0 && options.messages.length <= 20
    && options.messages.every(message => message && ['user', 'model'].includes(message.role)
      && Array.isArray(message.parts) && message.parts.length > 0 && message.parts.length <= 10
      && message.parts.every(part => part && typeof part.text === 'string' && part.text.length <= 100_000));
}

let detected;

export async function detectCLIs() {
  if (detected && Date.now() - detected.at < 30_000) return detected.value;
  const probe = command => new Promise(resolve => {
    const child = spawn(command, ['--version'], {stdio: 'ignore'});
    const timer = setTimeout(() => { child.kill('SIGKILL'); resolve(false); }, 3_000);
    child.on('error', () => { clearTimeout(timer); resolve(false); });
    child.on('close', code => { clearTimeout(timer); resolve(code === 0); });
  });
  const [codex, claude] = await Promise.all([probe('codex'), probe('claude')]);
  detected = {at: Date.now(), value: {'codex-cli': codex, 'claude-cli': claude}};
  return detected.value;
}

export function cliInvocation(provider, outputFile) {
  if (provider === 'codex-cli') {
    return {command: 'codex', args: [
      'exec', '--ignore-user-config', '--ignore-rules', '--ephemeral', '--skip-git-repo-check',
      '--sandbox', 'read-only', '-c', 'features.shell_tool=false', '-c', 'web_search="disabled"',
      '--color', 'never', '--output-last-message', outputFile, '-',
    ]};
  }
  if (provider === 'claude-cli') {
    return {command: 'claude', args: [
      '--print', '--output-format', 'json', '--tools', '', '--strict-mcp-config',
      '--mcp-config', '{"mcpServers":{}}', '--setting-sources', '',
      '--disable-slash-commands', '--no-session-persistence',
    ]};
  }
  throw new Error('Choose Codex CLI or Claude Code.');
}

export async function runCLI(provider, options, signal) {
  const directory = await mkdtemp(join(tmpdir(), 'learn-ai-tutor-'));
  const outputFile = join(directory, 'answer.txt');
  const {command, args} = cliInvocation(provider, outputFile);
  const prompt = [
    'Answer the tutoring question using only the supplied context and your knowledge. Do not use tools or access files.',
    options.systemInstruction,
    'CONVERSATION (JSON data; model means a previous assistant answer):',
    JSON.stringify(options.messages),
    'Write only the next assistant answer.',
  ].join('\n\n');

  try {
    const stdout = await new Promise((resolve, reject) => {
      const child = spawn(command, args, {cwd: directory, stdio: ['pipe', 'pipe', 'pipe'], signal});
      let output = '';
      let failure;
      let forceTimer;
      const terminate = (error) => {
        failure = error;
        child.kill('SIGTERM');
        forceTimer ??= setTimeout(() => child.kill('SIGKILL'), 2_000);
        forceTimer.unref();
      };
      const timer = setTimeout(() => terminate(new Error(`${command} timed out after two minutes. Try a shorter question.`)), 120_000);
      const onAbort = () => terminate(signal.reason);
      signal.addEventListener('abort', onAbort, {once: true});
      child.stdout.on('data', chunk => {
        output += chunk;
        if (output.length > 1_000_000) terminate(new Error(`${command} returned too much output.`));
      });
      child.stderr.resume();
      child.stdin.on('error', () => {});
      child.on('error', error => {
        failure = error.code === 'ENOENT'
          ? new Error(`${command} is not installed or is not on PATH. Install it and restart the bridge.`)
          : error;
      });
      child.on('close', code => {
        clearTimeout(timer);
        clearTimeout(forceTimer);
        signal.removeEventListener('abort', onAbort);
        if (failure) reject(failure);
        else if (code !== 0) reject(new Error(`${command} failed. Check its sign-in and model access in your terminal, then retry.`));
        else resolve(output);
      });
      child.stdin.end(prompt);
    });
    if (provider === 'codex-cli') return (await readFile(outputFile, 'utf8')).trim();
    const result = JSON.parse(stdout);
    if (result.is_error || typeof result.result !== 'string') {
      throw new Error('Claude Code could not answer. Check its sign-in and usage limits in your terminal.');
    }
    return result.result.trim();
  } finally {
    await rm(directory, {recursive: true, force: true});
  }
}

export function createBridge({token, origins = DEFAULT_ORIGINS, run = runCLI, detect = detectCLIs}) {
  if (!token) throw new Error('A bridge token is required.');
  let busy = false;
  return createServer(async (request, response) => {
    const send = (status, body) => {
      if (!response.destroyed) {
        response.writeHead(status, {'Content-Type': 'application/json', 'Cache-Control': 'no-store'});
        response.end(JSON.stringify(body));
      }
    };
    const origin = request.headers.origin;
    const host = request.headers.host ?? '';
    if (!/^(127\.0\.0\.1|localhost):\d+$/.test(host)
      || !origin || (!localOrigin(origin) && !origins.includes(origin))) {
      send(403, {error: 'This site is not allowed to use the local AI bridge.'});
      return;
    }
    response.setHeader('Access-Control-Allow-Origin', origin);
    response.setHeader('Vary', 'Origin');
    if (request.url !== '/ask' && request.url !== '/pair') return send(404, {error: 'Not found.'});
    if (request.method === 'OPTIONS') {
      response.writeHead(204, {
        'Access-Control-Allow-Methods': 'GET, POST, OPTIONS',
        'Access-Control-Allow-Headers': 'Content-Type, X-AI-Bridge-Token, X-AI-Bridge-Pair',
        'Access-Control-Allow-Private-Network': 'true',
      });
      response.end();
      return;
    }
    if (request.url === '/pair') {
      if (request.method !== 'GET') return send(405, {error: 'Use GET.'});
      if (request.headers['x-ai-bridge-pair'] !== '1') return send(400, {error: 'Pairing needs the X-AI-Bridge-Pair header.'});
      return send(200, {token, providers: await detect()});
    }
    if (request.method !== 'POST') return send(405, {error: 'Use POST.'});
    const supplied = Buffer.from(String(request.headers['x-ai-bridge-token'] ?? ''));
    const expected = Buffer.from(token);
    if (supplied.length !== expected.length || !timingSafeEqual(supplied, expected)) {
      return send(401, {error: 'Bridge token does not match. Copy the token from the bridge terminal into AI settings.'});
    }
    if (!/^application\/json(?:;|$)/i.test(request.headers['content-type'] ?? '')) {
      return send(415, {error: 'Send application/json.'});
    }

    const controller = new AbortController();
    const onClose = () => controller.abort();
    response.on('close', onClose);
    let acquired = false;
    try {
      const chunks = [];
      let size = 0;
      for await (const chunk of request) {
        size += chunk.length;
        if (size > MAX_BODY) {
          send(413, {error: 'Conversation is too large. Clear the chat or ask a shorter question.'});
          return;
        }
        chunks.push(chunk);
      }
      let body;
      try {
        body = JSON.parse(Buffer.concat(chunks).toString('utf8'));
      } catch {
        return send(400, {error: 'Send valid JSON.'});
      }
      if (!body || !['codex-cli', 'claude-cli'].includes(body.provider) || !validOptions(body.options)) {
        return send(400, {error: 'Send a supported provider, page context and conversation.'});
      }
      if (controller.signal.aborted) return;
      if (busy) return send(429, {error: 'The bridge is answering another question. Wait a moment and retry.'});
      busy = true;
      acquired = true;
      const text = await run(body.provider, body.options, controller.signal);
      if (!text) throw new Error('The CLI returned an empty answer. Try again.');
      send(200, {text});
    } catch (error) {
      if (!controller.signal.aborted) send(502, {error: error.message || 'The local CLI could not answer.'});
    } finally {
      if (acquired) busy = false;
      response.removeListener('close', onClose);
    }
  });
}

if (process.argv[1] && import.meta.url === pathToFileURL(process.argv[1]).href) {
  const token = randomBytes(32).toString('hex');
  const port = Number(process.env.AI_BRIDGE_PORT || 4318);
  const origins = [...DEFAULT_ORIGINS, ...(process.env.AI_BRIDGE_ORIGINS || '').split(',').filter(Boolean)];
  const server = createBridge({token, origins});
  server.on('error', error => {
    console.error(`Could not start AI bridge: ${error.message}`);
    process.exitCode = 1;
  });
  server.listen(port, '127.0.0.1', () => {
    console.log(`AI bridge: http://127.0.0.1:${port}\nAsk AI pairs with this bridge on its own: open the site, pick Codex CLI or Claude Code, and the token fills in.\nManual fallback token: ${token}\nKeep this terminal running. Sign in first with codex login or claude auth login. CLI usage follows your provider account limits.`);
  });
}
