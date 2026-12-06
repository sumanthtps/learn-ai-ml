import {saveAISettings, type AISettings} from './aiSettings';
import {generateWithAI, type GenerateOptions} from './gemini';

export const BRIDGE_OFFLINE = 'Cannot reach the local AI bridge. Run npm run ai:bridge on this computer and allow local network access if your browser asks.';

export type BridgeProviders = {'codex-cli': boolean; 'claude-cli': boolean};
export type BridgePairing = {token: string; providers: BridgeProviders};

const BRIDGE_ADDRESS_HELP = 'Use a local bridge address such as http://127.0.0.1:4318.';

export function bridgeAddressProblem(address: string): string {
  try {
    const url = new URL(address);
    if (url.protocol !== 'http:' || !['127.0.0.1', 'localhost'].includes(url.hostname)
      || url.username || url.password || url.search || url.hash || url.pathname !== '/') {
      return BRIDGE_ADDRESS_HELP;
    }
  } catch {
    return BRIDGE_ADDRESS_HELP;
  }
  return '';
}

export function askAIConfigurationError(settings: AISettings): string {
  if (settings.askAIProvider === 'auto') {
    return settings.geminiApiKey.trim() || settings.groqApiKey.trim()
      ? '' : 'Add a Gemini or Groq key, or choose a CLI provider in AI settings.';
  }
  if (!settings.cliBridgeToken.trim()) return 'Add the local bridge token in AI settings.';
  return bridgeAddressProblem(settings.cliBridgeUrl);
}

export function askAIReadinessError(settings: AISettings): string {
  return settings.askAIProvider === 'auto'
    ? askAIConfigurationError(settings)
    : bridgeAddressProblem(settings.cliBridgeUrl);
}

export async function pairBridge(address: string, signal?: AbortSignal): Promise<BridgePairing> {
  const problem = bridgeAddressProblem(address);
  if (problem) throw new Error(problem);
  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), 3_000);
  const relay = () => controller.abort();
  signal?.addEventListener('abort', relay, {once: true});
  try {
    let response: Response;
    try {
      response = await fetch(new URL('/pair', address), {
        headers: {'X-AI-Bridge-Pair': '1'},
        cache: 'no-store',
        signal: controller.signal,
      });
    } catch {
      if (signal?.aborted) throw new DOMException('Stopped', 'AbortError');
      throw new Error(BRIDGE_OFFLINE);
    }
    const body = await response.json().catch(() => ({})) as {token?: string; providers?: Partial<BridgeProviders>; error?: string};
    if (!response.ok) throw new Error(body.error || `The local AI bridge refused pairing (${response.status}).`);
    if (typeof body.token !== 'string' || !body.token) {
      throw new Error('This bridge is too old to pair. Pull the latest project files and restart npm run ai:bridge.');
    }
    return {
      token: body.token,
      providers: {
        'codex-cli': body.providers?.['codex-cli'] === true,
        'claude-cli': body.providers?.['claude-cli'] === true,
      },
    };
  } finally {
    clearTimeout(timer);
    signal?.removeEventListener('abort', relay);
  }
}

export async function ensureBridgeToken(settings: AISettings, signal?: AbortSignal, force = false): Promise<AISettings> {
  if (settings.askAIProvider === 'auto' || (!force && settings.cliBridgeToken.trim())) return settings;
  const {token} = await pairBridge(settings.cliBridgeUrl, signal);
  const paired = {...settings, cliBridgeToken: token};
  saveAISettings(paired);
  return paired;
}

export async function generateTutorAnswer(
  settings: AISettings,
  options: GenerateOptions,
  signal?: AbortSignal,
): Promise<{text: string; provider: string; fallbackReason?: string}> {
  let current = settings;
  if (current.askAIProvider !== 'auto' && !current.cliBridgeToken.trim()) {
    current = await ensureBridgeToken(current, signal);
  }
  const problem = askAIConfigurationError(current);
  if (problem) throw new Error(problem);
  if (current.askAIProvider === 'auto') return generateWithAI(current, options, signal);

  const provider = current.askAIProvider === 'codex-cli' ? 'Codex CLI' : 'Claude Code';
  const post = async (token: string) => {
    try {
      return await fetch(new URL('/ask', current.cliBridgeUrl), {
        method: 'POST',
        signal,
        headers: {'Content-Type': 'application/json', 'X-AI-Bridge-Token': token},
        body: JSON.stringify({provider: current.askAIProvider, options}),
      });
    } catch (error) {
      if (signal?.aborted || (error as Error).name === 'AbortError') throw error;
      throw new Error(BRIDGE_OFFLINE);
    }
  };
  let response = await post(current.cliBridgeToken.trim());
  if (response.status === 401) {
    current = await ensureBridgeToken(current, signal, true);
    response = await post(current.cliBridgeToken.trim());
  }
  const body = await response.json().catch(() => ({})) as {text?: string; error?: string};
  if (!response.ok) throw new Error(body.error || `Local AI bridge failed (${response.status}).`);
  if (typeof body.text !== 'string' || !body.text.trim()) throw new Error(`${provider} returned an empty answer.`);
  return {text: body.text.trim(), provider};
}
